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
answers. `do_bench` reports **8% more time** than `do_bench_cudagraph` for a large matrix multiply
(GEMM), but **3.4 times as much** for a 1 MiB read. The kernel, GPU and input data are the same in each pair
[[c]](#kt-a-endnote-c). Which time is right? <!-- H10 -->

Neither, and both. `do_bench` times each call on its own, after flushing the cache.
`do_bench_cudagraph` times many calls back to back, on inputs that are already in cache. A benchmark
does not measure "the" time of a kernel. It measures the kernel under the conditions the benchmark
creates.

Figure 1 asks two questions. How far apart are the seven methods' answers? And how much does
each answer change when you repeat the measurement? The **spread** compares the longest and
shortest means. The **coefficient of variation (CV)** measures how much one method varies across
ten fresh processes. A low CV means the result repeats, even if another method disagrees.

**For timing a kernel in isolation on MI355X, we recommend graph replay over rotating copies.**
Use at least 4 ms of work per replay and enough copies to pass at least 512 MiB of other data
before reusing a copy. If you don't know the GPU's starting state, [warm up for 25 s and measure
for 5 s](#kt-a-goal) [[a]](#kt-a-endnote-a). We use this protocol as our reference in Figure 1.

```{figure} ./images/figure-1-methods.svg
:align: center
:alt: Seven timing methods on MI355X show spreads of 538% for the 1 MiB read, 36% for the 64 MiB read, 106% for the GLM-5 GEMM and 8% for the power-bound GEMM. The rotating graph's highest CV is 0.62%.

**Figure 1. Only graph replay over rotating copies kept CV below 1% on all four kernels [[c]](#kt-a-endnote-c).**
```
<!-- H10 -->

For the GLM-5 GEMM, our reference reports 25% more time than `do_bench_cudagraph` (7.39 versus
5.91 µs), yet their CVs are just 0.06% and 0.10%, respectively [[c]](#kt-a-endnote-c).
We called each Triton helper once per process, with its own warm-up. The event and trace examples
used one loop after one untimed launch. [Table 2](#kt-a-methods-table) explains what each timer
counts. The methods differ in how long they run as well as how they time the kernel.

**A known change shows the same variation.** We then gave each method a change whose direction we
knew. The same kernel did 31/32 of its work: a 62 MiB instead of a 64 MiB read, K = 1984 instead of
2048 for the GLM-5 GEMM, and K = 7936 instead of 8192 for the power-bound GEMM. Each method timed both
versions in ten pairs of fresh processes (Figure 2). The 3.1% cut in work is a point of comparison,
not a prediction: the time need not fall by the same amount.

```{figure} ./images/figure-2-known-change.svg
:align: center
:alt: Seven timing methods each timed three workloads with 3.1% less work, shown as the change in mean time and ten triangles, one per pair of runs. For the smaller read, do_bench and do_bench_proton report 15.5% and 26.8% more time, with pairs pointing both ways, and the kernel trace reports 8.3% less. For the GLM-5 GEMM, do_bench_cudagraph reports 7.6% less time and the kernel trace 5.2% less. For the power-bound GEMM, do_bench and do_bench_proton report 0.8% and 0.5% less, with pairs pointing both ways. Graph replay over rotating copies reports 1.4%, 2.9% and 2.5% less, with every pair pointing the same way.

**Figure 2. With 3.1% less work, the methods disagree on the direction in some pairs and on the size of the change. Blue cells changed by at least 1.5 times the change in work [[c]](#kt-a-endnote-c).**
```

Several methods pointed the right way in every pair yet disagreed on the size of the change: from
1.4% to 8.3% less time for the read, and from 1.7% to 7.6% for the GLM-5 GEMM. Others pointed
different ways in different pairs. On the 62 MiB read, the two Triton helpers that flush the cache
reported more time for less work on average; on the power-bound GEMM they saw less than 1%. With the
kernel left unchanged, every method stayed within its own run-to-run variation
[[c]](#kt-a-endnote-c). A method that ranks two versions correctly can still misstate the size of the
difference, so check both before you quote a speedup.

To understand why the times differ, ask [what the timer counts](#kt-a-part-1),
[whether the data is already in cache](#kt-a-part-2), and
[what clock the GPU runs at](#kt-a-part-3). For each, we show what changes the result and how to check it.

**Does the kernel reach the GPU's power limit?** When it does, the GPU lowers its clock.
A pause in the benchmark or a change in input values can then make the same instructions
run faster. A kernel already running near full clock has much less to gain. That distinction
helps explain why a timing method can look reliable on one kernel and mislead you on another.

After the three parts, [The boost after idle time](#kt-a-boost) shows why even a short pause changes
the next result, and [the last section](#kt-a-choose) helps you choose between a repeatable number
and a representative one.

This post is for kernel developers, compiler engineers, and anyone who writes or runs a benchmark
harness, including coding agents that tune kernels. You need no hardware background. The FP16 GEMMs
build on the kernels of
[From Naive to Near-Peak: Building High-Performance GEMM Kernels with Gluon](https://rocm.blogs.amd.com/software-tools-optimization/gluon-gemm-tutorial/README.html).
[Measuring Max-Achievable FLOPs – Part 2](https://rocm.blogs.amd.com/software-tools-optimization/measuring-max-achievable-flops-part2/README.html)
sets out the conditions for measuring the peak throughput of one GEMM; here we vary the conditions
and measure what each one changes.

(kt-a-kernels-and-words)=

**The kernels.** Our main benchmarks are listed below. A GEMM is a matrix multiply, written M×N×K.
Two MI355X kernels in particular come from AITER. With random-normal inputs and back-to-back
launches, the **large Gluon GEMM** reaches the socket power limit. We call it the **power-bound
GEMM**. The **GLM-5 skinny GEMM** uses AITER's tuned BF16 FlyDSL kernel. Run alone on MI355X,
it spends nearly all its time below that limit [[c]](#kt-a-endnote-c).
“Skinny” describes the matrix shape. It doesn't tell you whether a particular implementation
will reach the power limit on your GPU.

| Kernel | What it is | What limits it | Time per kernel on MI355X |
|---|---|---|---|
| 1 MiB read | reads 1 MiB from memory | *launch-bound*: it finishes before the host can launch the next kernel | about 2 µs |
| 64 MiB read | reads 64 MiB from memory | *memory-bound*: how fast memory delivers data | about 12 µs |
| Large-input skinny GEMM | a 64×65536×8192 GEMM with a 64×256 tile | *memory-bound*: its inputs are larger than the GPU's cache | about 200 µs |
| GLM-5 skinny GEMM | a 64×4096×2048 GEMM with a 32×32 tile | launches 256 workgroups for 256 compute units; stays below the power limit in the cache comparison | about 7 µs |
| Below-limit GEMM example | a 2048×2048×8192 GEMM with a 256×256 tile | only 64 workgroups on a GPU with 256 compute units; this configuration stays below the power limit | about 140 µs |
| Power-bound GEMM | a 4096×4096×8192 GEMM | *power-bound*: at full clock it would draw more than the GPU's power limit, so the GPU lowers its clock | 185 to 187 µs |

**Table 1. The main benchmark kernels [[a]](#kt-a-endnote-a), [[d]](#kt-a-endnote-d).**

We use the below-limit configuration to contrast behavior with the power-bound GEMM. Its tile
matches the larger GEMM's tile; it is not a tuning recommendation for the smaller shape.

**The words.**

- **Kernel, launch, host.** A kernel is a function that runs on the GPU; one run of it is a launch.
  The host is the CPU program that launches kernels.
- **Event pair.** Two timestamps that the host asks the GPU to record in its queue, one before the
  work and one after (`torch.cuda.Event`). The reported time is their difference.
- **Graph replay.** Record a sequence of launches once (`torch.cuda.CUDAGraph`), then submit the
  whole sequence with one host call, a replay. The host no longer has to launch each kernel separately.
- **Rotating copies.** Several separately allocated copies of every input and output, used in turn,
  so a launch does not find its data in cache from the launch before.
- **Flush.** An extra kernel that reads or writes a large buffer to push other data out of the cache.
- **Clock.** How many cycles the GPU's compute logic runs each second, in MHz. The GPU changes it
  while it runs. The GPU has eight compute dies, each with its own clock; we quote the slowest
  die's unless we say "mean".
- **Power limit.** The GPU's power budget, 1,400 W on our MI355X system. We also record the
  fraction of time the firmware reports that limit active. A short power reading in watts
  alone doesn't tell you whether the limit was active.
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
| Graph + rotating copies (our reference) | events at replay boundaries, elapsed time divided by the number of launches | rotate tensors of 1 MiB or more; for GLM-5 only the weights rotate; no per-call flush |

**Table 2. The seven methods of Figure 1.**

Triton's autotuner times every configuration with `do_bench` unless you pass another function
through its `do_bench=` argument, so the timing method can change which configuration it selects.

The [AITER offline Triton/Gluon sweep](https://github.com/ROCm/aiter/blob/6bc089a6bc1a029db3e294f96d0f35e1308fe637/aiter/ops/triton/utils/_triton/tuning/harness.py#L49-L103)
also times graph replays and can rotate inputs. It ranks configurations by the median of 25
replays. Our recommendation specifies how much work to capture, how much data to pass between
uses of each copy and how long to run before collecting times. The next three parts explain
how we chose those settings.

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

**Why.** When the GPU finishes a kernel, is the next one already queued? Follow the arrows
from each host call to the work it launches in Figure 3.

```{figure} ./images/figure-3-loop-vs-graph.svg
:align: center
:alt: The first 32 reads span 467 microseconds in eager mode, including 383 microseconds of gaps, and 132 microseconds in one graph replay with no gaps between reads. The host queues three more replays before the first finishes. In eager mode the compute-bound GEMMs also run without visible gaps.

**Figure 3. The brackets in A and B span the same 32 reads, from the first kernel's start to the last kernel's end. They use kernel timestamps from `rocprofv3 --sys-trace`, not event pairs. Tracing changes the timings, so use these spans to see the gaps, not to estimate a speedup [[c]](#kt-a-endnote-c).**
```

**A. Short kernels can leave the GPU idle.** In a plain loop (eager mode), the host submits
one read at a time. We measured 7.2 µs per launch through Triton and 2.5 µs from C++
[[a]](#kt-a-endnote-a). The GPU finishes the 1 MiB read before Triton can submit the next
one. An event pair around the loop counts every hatched wait between reads and can also
include time before the first read or after the last. <!-- T2 -->

**B. Graph replay replaces many host calls with one.** We capture the sequence of 32 reads
once. Each replay submits all 32 with one host call, so the GPU can run them back to back.
The host queues replays 2–4 before the first finishes. The small gaps between replays fall
outside the bracket but count when one event pair surrounds multiple replays [[c]](#kt-a-endnote-c).

**C. Longer kernels can hide launch overhead.** In eager mode, the host queues the next
two compute-bound GEMMs while the first runs. Each GEMM starts as soon as the previous one
finishes. This loop needs no graph to keep the GPU busy.

**What if you time each call?** The GPU timestamps an event when it reaches it in the stream.
If it reaches the start event before the kernel is ready, the wait counts. If the host has
already queued the kernel, that launch work can be hidden. A delay in submitting the stop event
can also count. Time between one stop and the next start is outside both pairs.

For the 64 MiB read on the same cached inputs, an event pair per kernel reports 12.52 µs
and one event pair around the whole loop reports 10.57 µs. That difference alone cannot tell
us how much time the GPU spent waiting for the host. `do_bench`, which also times each call,
reports 23% more time than our reference for this read, and 26% more when its flush
is replaced by a read, so the flush is not the cause [[a]](#kt-a-endnote-a). Per-kernel times also hide the gaps: with
an event pair around every kernel, the whole loop runs for 3 to 43% longer than its per-kernel
times add up to, most for the two reads [[a]](#kt-a-endnote-a). <!-- H10, F1b, T8 -->

**How long is long enough?** There is no universal cutoff for eager execution. How quickly
the host can submit kernels depends on the CPU, the framework, the launcher and any other
work between calls.

For example, the GLM-5 GEMM ran for 7.34 µs by its own timestamps in a plain loop, with
median gaps of 54 to 58 µs between dispatches. The untraced event-pair loop measured 57.56 µs per call,
including host work in AITER's Python FlyDSL launcher. On the same buffers, preparing the compiled
dispatch and its tensor arguments once reduced the loop time from 57.36 to 6.18 µs per call. Graph
replay avoids repeating that host work between kernels [[d]](#kt-a-endnote-d).

**Rule.** For timing a kernel in isolation, we recommend graph replay by default. This saves
you from having to check whether the host keeps up for every kernel and launcher. On MI355X,
use at least 4 ms of GPU work per replay and time the replays with one event pair. At that
length, the 2.4 to 3.3 µs of GPU overhead per replay adds less than 0.1% [[a]](#kt-a-endnote-a). <!-- T5 -->

(kt-a-check-empty)=

**Check: the empty kernel.** Time a kernel that does nothing with your harness. The result should be
within 10% of the back-to-back floor, which is the smallest time per kernel you can reach by making
the graph longer: 1.55 µs on MI355X. Our graph replay reports 1.56 µs. A plain
loop reports 9.3 µs and fails [[a]](#kt-a-endnote-a). <!-- K1, T4, T6 -->

### A profiler changes the run it measures

`rocprofv3` can record each kernel's start and end (a kernel trace), read hardware counters for
each kernel (counter collection, `--pmc`), or record the instructions of a few launches (a thread
trace).

**What we saw.** Counter collection increased the elapsed time per launch for both MI355X GEMMs.
Only the power-bound GEMM appeared to run substantially *faster* inside the profiler (Table 3).

| GPU | Kernel | Kernel duration reported by the tool | Elapsed time per launch, including gaps |
|---|---|---|---|
| MI355X | Power-bound GEMM | 8.6 to 10.3% less | 1.14 to 1.29 times as long |
| MI355X | Below-limit GEMM example | within 0.4% | 1.29 to 1.54 times as long |
| MI355X | 64 MiB read | 3.7 to 4.0% more | 4.6 to 7.6 times as long |

**Table 3. The effect of counter collection. Both timing columns use the event time per launch on the same GPU without a profiler as the baseline [[a]](#kt-a-endnote-a).**
<!-- P1, P1b, P2 -->


**Why.** Counter collection leaves 41 to 78 µs of idle time after every kernel on MI355X [[a]](#kt-a-endnote-a). After
idle time a power-bound kernel can run at a higher clock ([Part 3](#kt-a-part-3)), so the tool times a
different run from the one you care about. Our below-limit example was already running near its
full clock, and counter collection made little difference to the time it reported.

**Rule.** Take times from a run with no profiler attached. Use counters for counts, never for time.
Back to back, the kernel trace reports at least about 4.2 µs per kernel, so in a graph use it only
for kernels that run for longer than about 5 µs [[a]](#kt-a-endnote-a). <!-- T4 -->

(kt-a-check-tool)=

**Check: with and without the tool.** Measure the wall time of the timed region with the tool and
without it. The two should agree within 1%.

```{note}
`do_bench_proton` reads each kernel's own timestamps, so it leaves out any launch delays that
fall inside `do_bench`'s event pairs, but it keeps the flush. On AMD GPUs it needs `ROCR_VISIBLE_DEVICES` rather than
`HIP_VISIBLE_DEVICES`, and a Proton session started before the first GPU call. It lengthens other
short kernels in its process, so time nothing else there [[a]](#kt-a-endnote-a).
```
<!-- H8, H9 -->


```{admonition} Key takeaways, Part 1
- One event pair around a loop counts every wait between kernels. For isolated kernel timing on MI355X, default to graph replay with at least 4 ms of work per replay.
- Anything that puts idle time between kernels changes the run. Take times with no profiler attached.
```

(kt-a-part-2)=

## Part 2: Where did the data come from?

A kernel that finds its inputs in cache can finish sooner than one that fetches them from memory.
A harness can change that by reusing buffers. Figure 4 compares one set of buffers with rotating
copies for the four kernels in Figure 1. We timed graph replays without a per-call flush.
Alongside the timings, we show how much data the GPU read from or wrote to
high-bandwidth memory (HBM) per launch.

```{figure} ./images/figure-4-cache-state.svg
:align: center
:alt: With buffer reuse, estimated HBM traffic per launch fell from 1 MiB and 64 MiB to about 32 KiB for both reads, from 16.5 to 0.49 MiB for the GLM-5 skinny GEMM and from 160 to 25.6 MiB for the power-bound GEMM. For both GEMMs, the remaining traffic matches writing the output. Time fell by 13.2%, 10.1%, 20.7% and 3.3%, respectively.

**Figure 4. With buffer reuse, estimated HBM traffic fell to about 32 KiB per launch for both the 1 MiB and 64 MiB reads [[d]](#kt-a-endnote-d).**
```

### One set of buffers keeps the data in cache

**What we saw.** With rotating copies, the difference in HBM traffic between the two reads
was about 63 MiB per launch. With one buffer set, that difference all but disappeared.
The kernels still read their full inputs, and both still wrote a partial sum per workgroup.
The 1 MiB read took 13.2% less time and the 64 MiB read took 10.1% less [[d]](#kt-a-endnote-d).
The GPU-wide measurement includes writes as well as reads. It doesn't tell us which cache
served the inputs or how much of the remaining traffic came from the stores. <!-- R1 -->

**Why.** Reuse helps when the inputs fit in cache and the kernel spends time waiting for data.
For the GLM-5 GEMM, reusing the same weights cut estimated HBM traffic per launch from 16.5 to 0.49 MiB
and time by 20.7%, from 7.384 to 5.859 µs [[d]](#kt-a-endnote-d).
By contrast, the `64×65536×8192` skinny GEMM has inputs larger than cache. In a plain loop it
reports the same time on one set as our reference does, within 0.3% [[a]](#kt-a-endnote-a).
<!-- R1a, H10 -->

For the power-bound GEMM, estimated HBM traffic per launch fell from 160 to 25.6 MiB, but the kernel took only
3.3% less time [[d]](#kt-a-endnote-d). It still had to perform the same matrix multiply under
the same power limit. The timing comparison measures the overall effect of reusing buffers,
not the cost of an individual cache miss.

For both GEMMs, most of the remaining traffic matches writing the output. When we rotated
only the output and kept one copy of each input, traffic per launch matched the output's size:
32 MiB for the power-bound GEMM and 0.5 MiB for GLM-5. The inputs came from cache
[[d]](#kt-a-endnote-d).
<!-- R1 -->

**Rule.** Rotate large tensors, including outputs. In Figure 4 we kept tensors smaller than
1 MiB fixed, so the reads reused their small output buffers and only the GLM-5 weights
rotated for the skinny GEMM [[d]](#kt-a-endnote-d).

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
averaging over 8 copies reduces that to about 0.2% [[a]](#kt-a-endnote-a). <!-- R3, A2 -->

On MI355X, read 256 MiB once after filling the copies and before timing. The data just written waits
in the cache and is written back to memory while the next kernels run, so the first 256 MiB of reads
run for 1.5 to 1.9 times as long as later ones. One read pass removes it [[a]](#kt-a-endnote-a). On another GPU, check
whether the first launches after filling the copies run for longer than later ones. <!-- R4 -->

(kt-a-check-cached)=

**Check: a cached run.** Choose a kernel whose inputs fit in cache. Compare one reused buffer
set with rotating copies. If the kernel spends much of its time waiting for data, look for a
speedup with reuse. Where possible, also compare estimated HBM bytes per launch as in Figure 4.
A compute- or power-bound kernel can generate less HBM traffic without a measurable speedup. <!-- K2 -->

(kt-a-check-copies)=

**Check: twice the copies.** Double the number of copies and time again. The result should change by
less than 0.5%. <!-- K3 -->

### A flush before every call is a kernel too

**What we saw.** `do_bench` writes 256 MiB of zeros before every call. For the large-input skinny GEMM it reports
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

**It depends on the GPU.** On the MI450 we tested, the same flush doesn't cause this write-back penalty: data
written a whole cache line at a time does not stay in the cache as changed data, so the inputs are
still cached when the timed call starts, as with no flush [[b]](#kt-a-endnote-b). <!-- F5 -->
The flush still does work. As [Part 3](#kt-a-part-3) shows, it can heat the GPU and change
the next kernel's clock even when that kernel stays below the power limit.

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
temperature limits [[a]](#kt-a-endnote-a). A kernel's time is the number of cycles that elapse while it
runs, divided by its compute clock:

```text
time = cycles / clock          # for example, 300,000 cycles / 1,500 MHz = 200 µs
```

We estimate elapsed cycles by multiplying the measured time by the measured clock. That estimate
includes cycles spent waiting, for example for data to arrive. It does not count how many
instructions ran. Three things change the clock:

- **The power limit.** A *power-bound* kernel would draw more than the limit at full clock, so the
  GPU lowers the clock until it fits. Several changes can then let the GPU raise its clock:
  input data in which fewer bits change, fewer instructions, a lighter neighbor, an idle gap. Our
  below-limit example is already near full clock: zero-filled inputs reduce its time by
  3.1%, against 20% for the power-bound GEMM [[a]](#kt-a-endnote-a). The limit is shared, too: a kernel's
  neighbors change the clock it runs at, as [Figure 9](#kt-a-choose) shows. <!-- I1, I1b -->
- **Heat.** A hotter chip can run at a lower clock even below the power limit.
- **History.** What the GPU allows next depends on the power it drew a moment ago.
  [The boost after idle time](#kt-a-boost) covers this.


(kt-a-check-clock)=

**Check: report the clock.** While the kernel runs back to back for a few seconds, run
`amd-smi metric -g <gpu> --clock` a few times. It prints eight clocks, `gfx_0` to `gfx_7`, one for
each compute die. Use the lowest: a kernel with work on every die ends when its slowest die
finishes. Checked against counters read inside the kernel, the lowest reading is within 0.3% of the
kernel's own clock for our below-limit example, and 1.5 to 2% too high for the power-bound GEMM.
With idle gaps or another kernel in the sampling window, it is the clock of whatever ran, and read
35 to 44% too high [[c]](#kt-a-endnote-c). Report the clock with the time, and report both clocks when two versions
ran more than 1% apart.

If firmware data is available, check how often the power limit is active during that same
run. Repeat the check when you change the inputs, the GPU or the mix of kernels. A clock
below the maximum is a reason to investigate, not proof that the kernel is power-bound.

```{note}
With amdgpu 6.19.14 and AMD SMI 26.5.0 [[c]](#kt-a-endnote-c), `amd-smi metric` did not disturb running work in 10 of
10 trials. With the older driver of [[a]](#kt-a-endnote-a) (amdgpu 6.16.6) it paused the work on every busy GPU of
the node, so there, read the clock in a separate run of the same kernel.
```

<!-- K4, C5, C6, O1 -->

### Unrealistic inputs change the clock, not the instructions

**What we saw.** With all-zero inputs, the power-bound GEMM reports 20% less time than with random
normal inputs on MI355X [[a]](#kt-a-endnote-a). The large-input skinny GEMM, which is memory-bound,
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
one question: will this kernel, with this data, ever run for real? With no added cap, the GPU chooses
its clock within its normal power and thermal limits.

- **If it will, leave the clock alone.** The clock the GPU gives the kernel is part of its
  performance.
- **If it won't, check whether the clocks match.** Deleting instructions for a diagnostic
  test can change the clock. A cap can bring the two kernels closer together.

### A kernel you will run: tune it at the clock it will get

Suppose you have 384 rows to compute. Three 128-row tiles cover them exactly. Two 256-row
tiles compute 512 rows, and you throw away half the last tile. Which would you pick?

We tried both in a Gluon BF16 GEMM on MI355X. The shape matches one GPU's share of the
[DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json)
output projection, or LM head, with the vocabulary split across two GPUs (tensor parallelism,
TP = 2). We used the same rotating inputs for each configuration. For the larger tile,
we either copied the last real row or masked the loads so the extra rows filled with zeros.
The outputs matched exactly on the first buffer set we checked [[c]](#kt-a-endnote-c).

**With a 1,750 MHz cap, the smaller tile takes 5.2% less time than the zero-padded larger
tile. With no added cap, it takes 1.0% more.** Tuning under the cap would pick the wrong
tile for uncapped execution (Figure 5) [[c]](#kt-a-endnote-c).

```{figure} ./images/figure-5-clock-and-inputs.svg
:align: center
:alt: Under a 1,750 MHz cap the 128×256 tile wins at 209.2 microseconds. Without the cap, filling the 256×256 tile's extra rows with zeros raises its clock from 1,582 to 1,678 MHz and cuts its time from 199.1 to 189.9 microseconds, beating the smaller tile's 191.8.

**Figure 5. The 128×256 tile wins under all four caps that limit both tiles. With no added cap, the 256×256 tile wins only when its extra rows contain zeros [[c]](#kt-a-endnote-c).**
```

**A. Which tile benefits more from a higher clock?** The cap is a ceiling. Both tiles in
panel A actually ran near 1,400 MHz under the 1,750 MHz cap. Remove the cap and the smaller
tile gains more clock speed but saves less time (Table 4). Its flatter curve is consistent
with more time spent waiting for memory, which a faster compute clock can't speed up. We measured
the reversal, not the exact clock at which the lines cross [[c]](#kt-a-endnote-c).

| Tile and row padding | 1,750 MHz cap | No added cap | Time saved by removing the cap |
|---|---|---|---|
| 128×256, none | 209.2 µs at 1,397 MHz | 191.8 µs at 1,778 MHz | 8.3% |
| 256×256, copy last row | 227.2 µs at 1,360 MHz | 199.1 µs at 1,582 MHz | 12.3% |
| 256×256, fill with zeros | 220.6 µs at 1,401 MHz | 189.9 µs at 1,678 MHz | 13.9% |

**Table 4. Each row compares the same configuration with and without the cap. Clocks are measured on the slowest compute die [[c]](#kt-a-endnote-c).**

**B. Why does the padding matter?** Follow the arrow. Both versions of the larger tile
reach the power limit and perform the same number of matrix operations. With zeros in
the discarded rows, the GPU sustains a 96 MHz higher clock. The kernel takes **4.6% less
time** than when it copies the last row, despite using 1.1% more estimated cycles
[[c]](#kt-a-endnote-c). Even how you fill rows you throw away can decide which tile wins.

**Rule.** If the workload runs uncapped, tune without an added cap. Use representative
inputs and report the clock each candidate reached.

### A kernel you won't run: when a clock cap makes a comparison fairer

How well does the large GEMM hide reads from shared memory behind matrix arithmetic?
One way to investigate is to remove those reads from the compiled kernel and time it again.
This test is called an *ablation*.

We removed the 64 instructions in the hot loop that read operands from the Local Data Share
(LDS) into registers. The GPU still copies data from global memory into LDS and executes the
same matrix fused multiply-add instructions (MFMAs). But the MFMAs now reuse the values
already in the registers. The stripped kernel no longer computes a correct GEMM [[c]](#kt-a-endnote-c).

We made **two pairs of kernels**. In each pair, the only difference is the missing reads:

- **Uncontrolled:** We left the original setup alone. Without the reads, some operand
  registers have no value defined by the kernel.
- **Repeated BF16:** We initialized all the operand registers with BF16 values from the
  first input tiles. We added the same setup to the full kernel so both pay for it.

```{figure} ./images/figure-6-stripped-kernel.svg
:align: center
:alt: Without a cap, removing LDS reads increases estimated cycles by 2.35% with uncontrolled registers but reduces them by 0.76% with repeated BF16 values. Under a 1,800 MHz cap both stripped kernels take about 1.3% fewer cycles than their respective full kernels.

**Figure 6. With no added cap, the two tests disagree on whether removing LDS reads saves cycles. When the measured clocks are close, both show about 1.3% fewer estimated cycles [[c]](#kt-a-endnote-c).**
```

**A. Why not just compare cycles?** With uncontrolled operands, removing the reads raised
the clock from 1,682 to 1,916 MHz. The stripped kernel took **10.18% less time but 2.35%
more estimated cycles**. With repeated BF16 values, the clock rose less and the stripped
kernel took 0.76% fewer cycles [[c]](#kt-a-endnote-c). Counting cycles doesn't remove the
clock's effect on execution. The global loads still run. If a memory wait lasts the same
number of nanoseconds, it costs more compute cycles at a higher clock.

**B. What changes under a cap?** We applied the same 1,800 MHz cap to both kernels in
each pair and checked the clocks they reached. With repeated BF16 operands the clocks
were less than 2 MHz apart, but socket power fell from 1,400 to 1,316 W. The time saving
shrank from 4.27% to 1.24% [[c]](#kt-a-endnote-c).

| Clock setting | Register initialization | Full kernel | Stripped kernel | Change in estimated cycles |
|---|---|---|---|---|
| No added cap | Uncontrolled | 179.70 µs | 161.41 µs | +2.35% |
| No added cap | Repeated BF16 | 179.83 µs | 172.15 µs | −0.76% |
| 1,800 MHz cap | Uncontrolled | 180.49 µs | 179.33 µs | −1.31% |
| 1,800 MHz cap | Repeated BF16 | 180.92 µs | 178.68 µs | −1.33% |

**Table 5. Each row compares the stripped kernel with its own full kernel under the same clock policy. All times are measured directly [[c]](#kt-a-endnote-c).**

The small difference at similar clocks suggests that this schedule hides much of the
read cost. It doesn't measure LDS latency or predict a speedup for a correct GEMM.
Removing reads changes the data the MFMAs use and the dependencies they wait on.

**Check what else a cap changes.** On MI355X the fabric clock, which memory access
depends on, stayed at 1,500 MHz in Figure 6. In a separate MI455X experiment, the same
stripped BF16 kernel ran with a fabric clock of 1,599 MHz without an added cap and
1,789 MHz with a 1,600 MHz compute clock cap [[b]](#kt-a-endnote-b), [[c]](#kt-a-endnote-c).

**Use the achieved clock when you quote a ceiling.** On the older software
the power-bound GEMM reaches 58% of the peak computed at the GPU's maximum clock, and 88% at its
own [[a]](#kt-a-endnote-a). <!-- Q1 -->

**Rule.** Control the operand values first. If removing instructions changes the clock,
use a cap to bring the clocks closer and verify both readings before comparing cycles.

### Give the GPU time to settle

Waking up the GPU and reaching a steady clock are two different parts of warm-up.
Figure 7 compares the same two BF16 shapes on both GPUs. The large GEMM reaches
the power limit on both. The GLM-5 skinny GEMM stays below it on both.
For the first two seconds we time four launches together and divide by four.
Each line compares a kernel with its own settled time.

```{figure} ./images/figure-7-warmup-from-cold.svg
:align: center
:alt: The first four skinny GEMMs take 167% more time than settled on MI355X and 175% more on MI455X. Both recover quickly. The large GEMM slows again on MI355X but takes 18.1% less time over the first 40 ms on MI455X.

**Figure 7. On both GPUs the skinny GEMM has the larger initial penalty but recovers sooner. The strip in B shows an example, not a stopping rule: warm up for 25 s, then measure for 5 s [[b]](#kt-a-endnote-b), [[c]](#kt-a-endnote-c).**
```

**What we saw.**

- **The first 0.1 s.** On MI355X the first four large GEMMs averaged 257 µs per launch,
  against 178 µs once settled. After wake-up the time dipped briefly, then rose to 38% above
  settled around 4 ms after the start [[c]](#kt-a-endnote-c).
- **A slow drift.** In a separate MI355X FP16 test, the power-bound GEMM's time
  rose by 0.8 to 0.9% over the first 60 s as the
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

**On MI455X** the first four large GEMMs took 3.7% less time than once settled. Over
the first 40 ms they averaged 93.9 µs per launch against 114.7 µs once settled, or
**18.1% less time**. By 100 ms the curve looks close to zero. Panel B shows why it is
too early to stop: the time dips again. Even the 25–30 s window was 0.27% below
settled in one of the three starts [[b]](#kt-a-endnote-b). <!-- S4, S5 -->

**What changes below the power limit?** The first four GLM-5 launches took more
than twice their settled time on both GPUs. Yet over the first 40 ms the skinny
GEMM averaged just 0.9% more time on MI355X and 0.5% more on MI455X. In that
same window the large GEMM took 7.6% more time on MI355X and 18.1% less on
MI455X [[b]](#kt-a-endnote-b), [[c]](#kt-a-endnote-c).

**Rule.** Start every measurement from the same state. Discard a warm-up, then measure until two
consecutive windows agree. Our MI355X reference uses windows of 10 s, or 33 s for a power-bound
kernel so that each covers a whole slow cycle, and stops when two agree within 0.25%. From a cold
start that is within 0.34% of the settled level, for 74 s of GPU time instead of 2 s [[a]](#kt-a-endnote-a). <!-- W2 -->

(kt-a-check-settled)=

**Check: two windows.** Two consecutive measurement windows should agree within your accuracy
target, for example 0.25% for a reference number. <!-- K7 -->

The rule has the same form on both GPUs, and its numbers have to be measured on each.

```{admonition} Key takeaways, Part 3
- Check whether the kernel reaches the power limit. An input change can raise a power-bound kernel's clock without changing its instructions.
- A kernel you will run: tune under the workload's clock policy. An added cap can reverse the ranking.
- For an ablation, control the operands and check the achieved clocks. A cap can bring them closer.
- Warm up from a known state, and stop when two windows agree.
```

(kt-a-boost)=

## The boost after idle time

After a 5 ms pause on MI355X, the large BF16 GEMM took **3.2% less time** per launch
in the first millisecond but **7.0% more time** over the first 20 ms. We took both
averages from the same runs and compared them with the average just before
the pause (Figure 8) [[c]](#kt-a-endnote-c).

**Rule.** Say which idle pattern you measured. Launch back to back for a repeatable number, or
reproduce the workload's own gaps for a representative one.
Check this with a power-bound kernel: a test below the limit can miss the effect.

(kt-a-check-idle)=

**Check: the idle share.** In a kernel trace of your harness (`rocprofv3 --kernel-trace`), add up the
kernels' durations and compare the sum with the wall time of the region. The idle share should be
what you meant to measure: it is under 1% for graph replay, and 86% for a plain loop of the 1 MiB
read [[a]](#kt-a-endnote-a).

**Why the result flips.** After a pause, a power-bound kernel can start at a higher clock
than it can sustain. We call that temporary rise the *boost*. On MI355X, the large GEMM's
mean compute clock rose from 1,742 MHz before the pause to 2,121 MHz in the first
2 ms, then fell to 1,434 MHz at 4 to 6 ms. The slowdown more than offset the
initial gain [[c]](#kt-a-endnote-c).

**On MI455X the boost lasted longer.** The large GEMM's clock averaged 1,322 MHz
before the pause, 1,486 MHz in the first 5 ms and 1,376 MHz even from 20 to 50 ms
after restart. Its average time per launch stayed below baseline in every 1 ms
interval in panel A. The 20 ms window in panel B lets us compare the GPUs;
it doesn't mark the end of the boost [[b]](#kt-a-endnote-b).

| Requested pause | MI355X large | MI455X large | MI355X skinny | MI455X skinny |
|---|---|---|---|---|
| 1 ms | +1.3% | −1.0% | −0.03% | +0.3% |
| 5 ms | +7.0% | −5.6% | +0.1% | +0.5% |
| 20 ms | +12.6% | −15.4% | +1.1% | +0.8% |

**Table 6. Change in average time per BF16 GEMM over the first 20 ms after restart, relative to the average just before the pause. Positive means more time. The pause itself is excluded [[b]](#kt-a-endnote-b), [[c]](#kt-a-endnote-c).**

```{figure} ./images/figure-8-boost-after-pause.svg
:align: center
:alt: After a 5 ms pause the MI355X large GEMM's clock rises briefly, then dips. Over the first 20 ms the large GEMM takes 7.0% more time on MI355X and 5.6% less on MI455X. The skinny GEMM takes 0.1% and 0.5% more time, respectively.

**Figure 8. The highlighted points at 5 ms in B summarize the shaded first 20 ms in A. Longer pauses push the two large GEMMs further apart, while both skinny GEMMs stay close to baseline. At 0 ms we kept work queued without a pause [[b]](#kt-a-endnote-b), [[c]](#kt-a-endnote-c).**
```

**Why the skinny GEMMs barely change.** Before the 5 ms pause the large GEMM spent
99.9% of the time at the power limit on [MI355X](./images/bf16-pauses.svg) and 100% on
MI455X. The skinny GEMM spent less than 0.1% there on either GPU. Its clock was already
high and changed little after restart. The [clock and power traces](./images/bf16-recovery.svg)
show the difference, but the kernels also differ in shape and implementation. This
comparison doesn't isolate power alone [[b]](#kt-a-endnote-b), [[c]](#kt-a-endnote-c).

**Check the power limit inside the timed window.** A wider skinny GEMM on MI455X
(64×8192×2048) spent 100% of its settled long-graph reference at the limit, but
only 3.1% of the reference before a 5 ms pause when we timed four launches at a
time. A power check from the long run would have misclassified the short one
[[b]](#kt-a-endnote-b).

### A short burst can finish before the slowdown

On MI355X a burst of four large FP16 GEMMs can fit
entirely in the brief boost: after a gap of 100 µs
to 1 ms in which the GPU does almost nothing, each GEMM of the burst runs for 5.6 to 8.2% less time
than back to back, and for 3.1 to 4.4% less after a gap of 5 to 20 ms, each timed by its own
timestamps [[a]](#kt-a-endnote-a). A benchmark that times short, isolated bursts reports the boost, and one that
times a sustained run after the same gap reports the dip. The other kernels change less: after gaps
of 5 to 20 ms the GEMM below the power limit runs for 1.2 to 1.7% more time, and a 64 MiB read
stays within 0.6% [[a]](#kt-a-endnote-a).

**A timer around each call, with host gaps between calls, reports neither.** For the power-bound
GEMM it reports from 5.6% less to 15.6% more time than back to back, depending on the gap, because
it counts the gap and the GPU's wake-up as well as the kernel [[a]](#kt-a-endnote-a).

**A cold start is the longest pause.** Over the first 20 ms on MI455X, the large BF16 GEMM
took 18.0% less time from cold than once settled, compared with 5.6% less after a 5 ms
pause than just before it [[b]](#kt-a-endnote-b). On MI355X it depends on how deeply the GPU has idled. After 60 s of idle it has dropped to its
lowest idle clock, and the first replay, which includes waking from it, runs for 349 µs per kernel
against about 188 µs at the steady level [[a]](#kt-a-endnote-a).

**When you measure matters as much as how long you measure.** A short burst can finish
before the slowdown. Report where the timer starts and stops relative to the pause,
which GPU you used and whether the kernel reached the power limit.


(kt-a-choose)=

## Repeatable or representative: choose what to reproduce

The checks in this post make a measurement repeat. They don't decide which conditions it should
reproduce. That is your choice, and it depends on the question you are asking.

### The reference repeats

Timed again in a new process, the power-bound GEMM's result repeats within about 0.2% on MI355X.
Over nine runs from cold, hot, and hot-then-idle starts, its standard deviation is 0.083% [[a]](#kt-a-endnote-a).

### A new allocation or another GPU changes it more

| What differs between two measurements | MI355X |
|---|---|
| Nothing: same GPU and memory, measured again in the same run | standard deviation 0.08 to 0.09% |
| The allocation: same GPU and data, new buffers | one set of buffers: up to 1.65% (a GEMM) and 1.4% (a read); eight rotating copies: about 0.2% (the GEMM) |
| The GPU: another GPU of the node, at the same time | 2.2% for the power-bound GEMM; 4.2% with `do_bench` |

**Table 7. How much the same kernel's measured time changes with the memory, the allocation, or the GPU. The GPU row is the range over eight GPUs [[a]](#kt-a-endnote-a).**

**Rule.** Compare two versions on the same GPU, each over many separately allocated copies, and name
the GPU. Don't start other GPU processes on the node while you time: on MI355X, a process that
opens the GPU driver and exits pauses the running work on every busy GPU of the node for about
0.75 ms [[a]](#kt-a-endnote-a).

(kt-a-check-same-gpu)=

**Check: the same GPU.** Record the GPU's PCI address with every result. Both versions should have
the same one.

### What runs next to the kernel can matter more than a repeat

**A kernel below the power limit on its own can still share a power-limited GPU.** On MI355X, we
alternated one launch of the power-bound GEMM with one launch of the GLM-5 skinny GEMM,
using generated inputs outside the model (Figure 9). The power-bound GEMM went from 189.1 to
185.4 µs (**2.0% less time**). The skinny GEMM went from 7.36 to 9.14 µs (**24.1% more time**).
With a 64 MiB read instead, the power-bound GEMM took 1.9% less time and the read took 2.5% more.
Each change compares mean time per launch with that kernel's own solo mean in the same round,
not with the time for the pair [[d]](#kt-a-endnote-d).

We replayed graphs over rotating buffers on one stream. After 162 s of warm-up, we used
`rocprofv3` to time each kernel from its own GPU start and end timestamps [[d]](#kt-a-endnote-d).

```{figure} ./images/figure-9-repeatable-vs-realistic.svg
:align: center
:alt: Bars left of zero show shorter power-bound GEMM launches; bars right of zero show longer partner launches. With one launch each, the skinny GEMM occupies 5% of traced time and takes 24.1% longer than alone, while the power-bound GEMM takes 2.0% less time. With 26 skinny GEMM launches, those changes are 1.5% more and 4.5% less, respectively. With one or 16 reads, the bars again point in opposite directions.

**Figure 9. One GLM-5 skinny GEMM per power-bound GEMM accounts for just 5% of traced time; 26 account for 52%. The penalty per skinny GEMM launch falls from 24.1% to 1.5% relative to running alone [[d]](#kt-a-endnote-d).**
```

**Why the mix matters.** One launch each sounds balanced, but the power-bound GEMM occupied
95% of the traced time. The GPU drew 1,401 W, as it did with the power-bound GEMM alone. Its mean
clock was 1,686 MHz: slightly above that GEMM alone (1,654 MHz), far below the skinny GEMM alone
(2,389 MHz). We then repeated the partner after each power-bound GEMM. The GPU spent 52% of
traced time on the 26 skinny
GEMMs, or 51% on the 16 reads. The counts stand in for **time spent on other work**; they do not
reproduce a model's kernel sequence, data dependencies, or cache traffic. In the 1:26 mix, socket power fell to
1,305 W and the mean clock rose to 2,076 MHz. The power-bound GEMM now took 4.5% less time
than alone, and the skinny GEMM took only 1.5% more. The readings are consistent with the mixed workload changing the GPU's clock;
they do not tell us the clock during an individual launch [[d]](#kt-a-endnote-d).

**What repeated?** In a fresh process on the same GPU, all four mixes again shortened the
power-bound GEMM and lengthened its partner in every measured round. The skinny GEMM took
26.6% longer than alone at 1:1, but only 1.8% longer at 1:26 [[d]](#kt-a-endnote-d).

**What if neither kernel is power-bound?** We alternated the GLM-5 skinny GEMM with the
64 MiB read, leaving the power-bound GEMM out entirely. With one launch each, the skinny
GEMM took **1.03% and 0.95% longer** than alone in two fresh processes, versus **24.1% and
26.6%** with the power-bound GEMM. The read changed by +0.28% and −0.01%. The GPU spent
about 1.3% of the time at its power limit in the skinny GEMM/read pair, versus at least 99.9% in the
two-GEMM pair. Across four skinny GEMM/read schedules, the skinny GEMM still took about 1%
longer and the read stayed within 0.3% of its solo time. The partner mattered even below
the limit, but the effect was much smaller. Changing partners also changes the memory work;
this comparison does not isolate power as the cause [[d]](#kt-a-endnote-d).

**Changing the order is a different test.** Keeping launch counts equal but switching every
four launches instead of after every launch made the read take 9.4% longer in the first
grouping sweep and 9.8% longer on repeat. The skinny GEMM took 12.2% less time initially,
but only 2.3% less on repeat; its repeat interval included no change. We would not count on
grouping to speed it up. See the [original sweeps](./images/figure-9-interleave-counts.svg)
and the [side-by-side replication](../../../../../projects/benchmarking/mre/results/blog/interleave_dec12_repeat_0806/replication.md)
[[d]](#kt-a-endnote-d).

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

(kt-a-goal)=

### Pick the measurement for your goal

There is no single warm-up period that works for every kernel and starting state. When the starting
state was unknown, the fixed window highlighted in Figure 7 (25 s of warm-up, then 5 s of measurement)
had a modeled worst-case error of 0.87% against the settled level for the power-bound GEMM. The
model covered three starting states: cold, straight after heavy work, and after heavy work followed
by 60 s of idle [[a]](#kt-a-endnote-a).

| Goal | What to hold fixed | Cost of one measurement | Difference from the settled level, MI355X power-bound GEMM |
|---|---|---|---|
| A quick A/B: is version 2 faster? | graph replay, rotating copies, back to back, both versions alternating on one GPU | seconds | up to 1.4% from a cold start (0.5 s warm-up, 2 s measured) |
| A tuning sweep over many configurations | the same, and start every candidate from the same state | seconds each | within 0.13% queued behind the previous candidate; 0.6 to 0.9% after 60 s of idle |
| A reference number to publish | warm up until two windows agree, then measure | tens of seconds to minutes | 0.34% from a cold start |
| What the kernel does in the model | its real neighbors and the workload's own gaps | depends on the model | not comparable |

**Table 9. A measurement for each goal [[a]](#kt-a-endnote-a).**


(kt-a-checklist)=

## Check your own harness

Each rule in this post has a check that a person, a script, or a coding agent can run with public
tools. Run them on the kernel you tune most.

| Check | How | Pass |
|---|---|---|
| [The empty kernel](#kt-a-check-empty) | Time a kernel that does nothing with your harness | within 10% of the back-to-back floor: 1.55 µs on MI355X |
| [With and without the tool](#kt-a-check-tool) | Compare the wall time of the timed region with the profiler on and off | within 1% |
| [A cached run](#kt-a-check-cached) | For inputs that fit in cache, compare one reused buffer set with rotating copies | less estimated HBM traffic per launch, or a speedup for a memory-sensitive kernel |
| [Twice the copies](#kt-a-check-copies) | Double the number of rotating copies and time again | the result changes by less than 0.5% |
| [The clock](#kt-a-check-clock) | Read the lowest of the eight clocks while the kernel runs back to back | reported with the time; both clocks given when two versions differ by more than 1% |
| [Two windows](#kt-a-check-settled) | Compare two consecutive measurement windows | they agree within your accuracy target, for example 0.25% |
| [The idle share](#kt-a-check-idle) | In a kernel trace, compare the sum of kernel durations with the wall time | the idle share is what you meant to measure |
| [The same GPU](#kt-a-check-same-gpu) | Record the GPU's PCI address with every result | both versions have the same address |

**Table 10. The eight checks [[a]](#kt-a-endnote-a).**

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

- **Scope.** One node of each GPU. The benchmarks cover FP16 and BF16 GEMMs, including model-shaped GEMMs, and
  reads. The GLM-5 experiments use the same shape with generated inputs, with a tuned kernel on
  MI355X and a default configuration on MI455X. We did not time kernels inside GLM-5.
- **One process for most effects.** Most MI355X effects were measured in one process on one GPU, with
  the conditions alternating in 5 s blocks over four rounds. Effects under about 0.5% from such runs
  would need one process per condition to confirm.
- **Two software sets on MI355X.** The clock checks and Figures 5 and 6 [[c]](#kt-a-endnote-c), the
  GLM-5 timing sweep, the cache comparison, and the new neighbor runs [[d]](#kt-a-endnote-d) use the
  updated driver and firmware, as does the BF16 timing comparison [[c]](#kt-a-endnote-c).
  Figures 7 and 8 use BF16 for both shapes on both GPUs. The implementations differ across GPUs.
  Figure 5 compares Gluon configurations on generated inputs, not inference inside DeepSeek-V4-Flash
  or a library's default dispatch. Figure 6 uses diagnostic kernels that reuse register values.
  Matching clocks more closely does not restore the missing operands.
- **The model run** used a different software stack, and we did not time the GEMM inside it.
- **MI450 series.** The MI455X results in Figures 7 and 8 and the clock-cap comparison come from one
  GPU, on pre-release hardware and software [[b]](#kt-a-endnote-b).


## Summary

A benchmark reports the kernel under the conditions the benchmark creates. To read a kernel time,
ask three questions: what did the timer count, where did the data come from, and what clock did the
kernel run at. On MI355X, a timer around a plain loop reports 8.93 µs for a kernel that runs for
2.65 µs; a writing flush adds 21% to the large-input skinny GEMM, and zero-filled inputs report 20%
less time for a power-bound GEMM [[a]](#kt-a-endnote-a). Reusing buffers cuts the tuned GLM-5 GEMM's
time by 20.7%. Alternating one launch of each GEMM gives the power-bound GEMM 2.0% less time
per launch but the GLM-5 kernel 24.1% more
[[d]](#kt-a-endnote-d). Over the first 20 ms after a 5 ms pause, the power-bound BF16 GEMM takes
7.0% more time on MI355X and 5.6% less on MI455X [[b]](#kt-a-endnote-b), [[c]](#kt-a-endnote-c).

**Tune under the clock policy you will use.** In Figure 5, a clock cap favors the smaller
tile. With no added cap, the way we fill the discarded rows changes which tile wins.
For a diagnostic test like Figure 6, a cap can help: removing LDS reads changed the
clock enough that even the cycle comparison reversed in one test [[c]](#kt-a-endnote-c).

**Check the power limit before generalizing from one kernel.** The same pause added
0.1% to the skinny GEMM's time on MI355X and 0.5% on MI455X [[b]](#kt-a-endnote-b),
[[c]](#kt-a-endnote-c). Testing only that shape would have missed both the sustained
slowdown and the longer boost. Measure the kernel with the inputs,
neighbors and GPU you care about. Matrix dimensions alone don't tell you whether it will
reach the power limit.

**Back to the two Triton timers.** Here is how each compares with our reference.

| Kernel | `do_bench` | `do_bench_cudagraph` | What differs |
|---|---|---|---|
| 1 MiB read | 198% more | 13% less | `do_bench` can count waits for the host inside each event pair; `do_bench_cudagraph` reads cached inputs |
| 64 MiB read | 22% more | 10% less | per-call timing; cached inputs |
| Large-input skinny GEMM | 21% more | 7% less | the writing flush; we have not explained the 7% |
| GLM-5 skinny GEMM | 64.5% more | 20% less | `do_bench` times each direct launch after a flush; `do_bench_cudagraph` reuses one set of weights |
| Power-bound GEMM | 7.8% more | within 0.1% | `do_bench` interleaves flushes with the GEMM; graph replay runs GEMMs back to back. The measurement windows differ too |

**Table 11. The two Triton timing functions against our reference. Four rows use the ten-process results from Figure 1 [[c]](#kt-a-endnote-c). The large-input skinny GEMM is a separate warmed-up comparison [[a]](#kt-a-endnote-a).**
<!-- H10 -->

Compare the last two columns of Table 12. Counter collection and a pause have little effect
on the reported times of the below-limit examples. Both change the power-bound GEMM's
time substantially. Reusing buffers, on the other hand, can matter more below the limit.

| Condition changed (against what) | Launch-bound | Memory-bound | Below-limit example | Power-bound |
|---|---|---|---|---|
| One timer around a plain loop (against our reference) | +300% (1 MiB read) | n/m | n/m | n/m |
| `do_bench` as shipped, warmed up (against our reference) | +196% (1 MiB read) | +23% (64 MiB read); +21% (large-input skinny GEMM) | n/m | −1.3 to −1.6%; +7.8% used once from idle, as in Figure 1 [[c]](#kt-a-endnote-c) |
| One set of buffers (against rotating copies) | −13.2% (1 MiB read) [[d]](#kt-a-endnote-d) | −10.1% (64 MiB read) [[d]](#kt-a-endnote-d) | −9.4% (2048×2048×8192); −20.7% (GLM-5) [[d]](#kt-a-endnote-d) | −3.3% [[d]](#kt-a-endnote-d) |
| Zero-filled inputs (against random normal) | n/m | within 0.41% (large-input skinny GEMM) | −3.1% | −20% |
| A 0.5 s warm-up and 2 s measurement from cold (largest difference from the settled level) | n/m | 1.15% (64 MiB read) | 0.23% | 1.4% |
| Counter collection (the tool's time, against no tool) | n/m | +3.7 to +4.0% (64 MiB read) | within 0.4% | −8.6 to −10.3% |
| First 20 ms after a 5 ms pause (against before the pause, BF16) [[c]](#kt-a-endnote-c) | n/m | n/m | +0.1% (GLM-5) | +7.0% |
| A 1,670 MHz clock cap (against no cap) | n/m | +6% (64 MiB read) | +33 to +35% | +18.6 to +18.7% |
| Hot-loop LDS reads removed (repeated BF16, against the full kernel at the same setting) [[c]](#kt-a-endnote-c) | n/m | n/m | n/m | −4.27% uncapped; −1.24% under a 1,800 MHz cap |
| Alternating launches (against each kernel alone) [[d]](#kt-a-endnote-d) | n/m | +2.5% (64 MiB read, 1:1 with the power-bound GEMM) | +24.1% (GLM-5 skinny GEMM, 1:1 with the power-bound GEMM) | −2.0% at 1:1 with the skinny GEMM; −4.5% at 1:26 |

**Table 12. Change in time on MI355X when a benchmark condition changes (+ more time, − less; n/m, not measured on its own). The effects do not add up [[a]](#kt-a-endnote-a), [[c]](#kt-a-endnote-c).**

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

*Kernels.* The original five of Table 1: a 1 MiB and a 64 MiB read, and FP16 GEMMs of 64×65536×8192
(64×256 tile), 2048×2048×8192 (256×256 tile, the below-limit example) and 4096×4096×8192
(256×256 tile, power-bound). Other kernels
behind single results: an empty kernel; a 16 MiB read (the first reads after filling the copies); a
512×32768×8192 GEMM (the cache-modifier comparison); a 4096×4096×7168 GEMM and a tiled read (the
allocation comparison); skinny GEMMs with K from 256 to 2,048; and a kernel that spins on one
workgroup to model near-idle gaps. The FP16 GEMMs in [a] use AITER's gfx950 Gluon kernel
(commit `2273f00f72` for the November runs, `6350d6f0ca` for the December runs), a port of the
tutorial's v9 kernel; the tests that delete loads use the tutorial's v9 kernel itself. Throughput is
2·M·N·K floating-point operations per GEMM, and the peak is 1,048,576 FP16 operations per clock
cycle, which is 2,517 TFLOPS at 2,400 MHz. Inputs are random normal unless stated.

*Reference.* A graph of at least 4 ms of launches, replayed back to back over separately allocated
copies of every tensor (at least 32, and enough to pass 512 MiB between two uses of a copy), after
one 512 MiB read, with an event after every replay. The rules in the text give the minimum (8
copies, a 256 MiB read, one event pair); the reference used more.

*Protocols.* "Three fresh processes" means one process per condition and three processes for each:
the warmed-up runs of the seven timing methods behind the numbers in Part 1 (Figure 1 is in [c]),
the `do_bench` comparisons, and the cache-modifier comparison. Other comparisons ran in one process, with the conditions
alternating in shuffled rounds of 5 s blocks, four rounds, after a warm-up that stops when two windows
agree: one set of buffers against rotating copies, input data, neighbors, bursts after gaps, and
the deleted loads. Each clock cap is its own run of that kind, compared with a run with no cap. The
profiler comparison is one run per tool. The warm-up, starting-state and pause results come from
separate long runs, three or more per condition. We evaluated the fixed measurement window in nine separate runs, three per starting
state. The modeled worst-case error adds two standard deviations to the largest absolute bias
across those states. This spread includes scatter around each state's mean error and differences
in settled levels between runs. Figures 7 and 8 use the same timing windows on both GPUs, detailed in [b].
The eight-GPU comparison ran two processes per GPU, on all GPUs at once.
Between three fresh processes, the reference's results differ by 0.02%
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

[b] Test Environment, MI450 series

Testing conducted by AMD from December 10 to 16, 2026, on one node of four MI450 series GPUs.
Figures 7 and 8 use MI455X measurements from December 15, and the clock-cap comparison
MI455X measurements from December 16.

*Reference.* That of [a], except that the rotation uses at least 8 copies and passes 384 MiB of other
data between two uses of a copy (1 GiB for tensors read with non-temporal loads), after one 384 MiB
read.

*Clock cap.* On `0001:01:00.0` we ran our v8 Gluon GEMM for gfx1250 (4096×4096×8192, BF16 inputs and
output, FP32 accumulation; not AITER's gfx950 implementation in [a]) and two versions with the hot-loop
loads removed, with no added cap and under caps of 1,000, 1,250 and 1,600 MHz, setting the cap before
each block. After a 180 s warm-up we alternated the conditions in 20 s blocks over two rounds, excluding
the first 5 s of each. Both fabric clock readings are for the version that keeps the prologue's
loads. Its mean compute clock was 1,427 MHz without an added cap and 1,238 MHz under the
1,600 MHz cap. Clocks come from the GPU's 1 ms firmware metrics.

*BF16 kernels on MI455X.* On `0001:01:00.0` (power management firmware 02.125.15.121),
we ran the v8 large GEMM and AITER's gfx1250 Gluon `gemm_a16w16` (`31f72a4081`),
both with BF16 inputs and output. For GLM-5 we used the default 64×32×256 tile
(128 workgroups) because AITER had no tuned entry for this shape. The wider
64×8192×2048 control used 256 workgroups. Its power comparison uses the last
minute of 608-launch graphs in three cold runs and the four-launch references
in six separate 5 ms pause trials. It is not a curve in either figure.

*Figure 7, both GPUs.* We cooled each GPU until the socket temperature fell less than
0.3 °C over 30 s, with a 300 s cap. On MI355X we also waited for the mean compute
clock to stay below 1,800 MHz for 1 s. On MI455X we used temperature alone. The idle
clocks just before launch were about 1,410 and 2,235 MHz, respectively.

For each of three cooled starts we queued four-launch graphs for
2 s, longer graphs for 300 s, then four-launch graphs for 2 s. Long graphs contained
32 and 576 launches on MI355X (large and skinny), 48 and 744 on MI455X. We compared
short graphs with the final short phase and longer graphs with their final minute.
After 100 ms we grouped replays by midpoint into 40 intervals per decade, weighting
by launch count. We kept six late submissions across the MI455X skinny short phases.
In a separate check with 96 launches per replay there were none. The first 40 ms
averaged 0.24% above the 96-launch baseline, versus 0.52% above the four-launch baseline.

*Figure 8, both GPUs.* The host queued long graphs for 29 s, then short graphs for 1 s
as the reference. For nonzero pauses we drained the queue and the host slept. At 0 ms
the next graph was already queued. We used the same graph size before and after each
pause: four launches for the large GEMM and 64 on MI355X or 96 on MI455X for GLM-5.
Before the 5 ms pause, the MI455X skinny graph averaged 515 µs per replay. The large
GEMM reference spanned about 0.84 s of GPU time on both GPUs because long graphs
were still queued at the switch.

We assigned replays by midpoint and divided total replay time by total launches.
Panel A uses 1 ms timing windows. Panel B uses a single 20 ms window from restart.
We report the mean and range of changes from each trial's reference, with six trials
per pause from 2 to 5 ms and three elsewhere. We kept a 5.4 ms excess span in one
MI455X large-GEMM reference at 10 ms. Omitting that trial changes the mean from
−11.1% to −10.9%. The clock traces in A show MI355X only. We average the eight
compute dies in 2 ms windows, then average across trials. MI455X firmware readings
in the supporting plot align to the timing trace to within about 1 ms.

Server manufacturers may vary configurations, which can yield different results. Performance may also
vary based on the use of the latest drivers and optimizations.

AMD system configuration:

- 4× AMD Instinct MI450 series GPUs, 432 GiB HBM4 each, 2,500 W power cap (MI455X, IFWI 113-M4500001-000B)
- CPU: AMD engineering sample (100-000001046-04)
- Host OS: Linux kernel 7.0.0
- GPU driver: amdgpu 7.1.0
- Software: ROCm 10.3.0 (October 26, 2026 build), PyTorch 2.15.0 (the ROCm 10.2 wheel), Triton 3.9.0 (commit `1910cac5e0`), rocprofv3 1.4.2, AMD SMI 27.2.0

(kt-a-endnote-c)=

[c] Test Environment, MI355X after a driver and firmware update

Testing conducted by AMD on December 10, 11, 15 and 16, 2026, on MI355X GPUs of the system in [a], after
a driver and firmware update: amdgpu 6.19.14, power management firmware 04.86.18.00, AMD SMI 26.5.0,
ROCm 7.14, PyTorch 2.13.0, and Triton 3.9.0.

*BF16 cold starts and pauses (Figures 7 and 8, December 15).* We used the GLM-5 FlyDSL kernel of [d] and the
4096×4096×8192 Gluon GEMM with BF16 inputs and output (AITER `6350d6f0ca`). We ran both
kernels on `0000:85:00.0` for cold starts and on `0000:65:00.0` for pauses. We kept the same
rotating buffers throughout each sweep. For cold starts we timed four launches together
to resolve the first few launches. We compared three cold starts per kernel with each
run's final four-launch phase. In one large-GEMM run, the longer graphs slowed down
between the two measurement windows and recovered before the reference phase.
We kept that start in Figure 7A and used a separate repeat for the settling curve in
Figure 7B. Using the repeat in A too would change the first 40 ms result from +7.6% to +7.9%.

For pauses we used the windows in [b] and included all 36 trials per kernel.

We repeated the skinny sweep with 64 launches because timing just four changed the load.
In the six 5 ms trials, switching from 576 launches per replay to four reduced mean socket
power from 944 to 821 W. Switching from 576 to 64 in the repeat reduced it from 950 to
940 W. Each 64-launch replay took 475 µs on average before the pause. The first 20 ms
after restart covered 42 replays in each trial.

For the supporting BF16 recovery plot, we assign replays and 1 ms firmware samples to the same 2 ms intervals
by midpoint. We average clocks across the eight compute dies and compute socket power from
energy differences. Time and clock use each run's own reference: the final four-launch phase
for cold starts and the same-size graphs just before the pause for restarts. The power-limit
percentages use the firmware's count of ticks with the limit active.

*Figure 1 and Table 11 (December 15).* Each kernel ran on one GPU: the 1 MiB read on `0000:85:00.0`,
the 64 MiB read on `0000:e5:00.0`, the GLM-5 GEMM of [d] on `0000:f5:00.0` and the power-bound GEMM
on `0000:95:00.0` (VBIOS build `00193069`, 1,400 W power limit, AITER `6350d6f0ca`, FlyDSL 0.4.1).
We shuffled the method order and ran ten fresh processes per method and kernel, each after 60 s
of idle time. Each cell reports the mean of the ten process results and their sample standard
deviation as a percentage of that mean. Comparisons use unrounded means.

The six non-rotating methods used one set of inputs. We called each Triton helper once with
`return_mode="all"` and averaged all returned samples, matching its default statistic.
The event and trace methods timed one loop after one untimed launch. We sized the loops for
about 100 ms at the earlier reference speed: 44,841, 8,514,
13,534 and 540 launches, respectively. For `rocprofv3 --kernel-trace` we averaged the target
kernel's dispatch durations in that loop. For GLM-5 we prepared the compiled FlyDSL dispatch and
arguments before timing so that the Python wrapper did not run between launches.

*Figure 2 (December 16).* Each kernel ran on its Figure 1 GPU with the Figure 1 protocol and loop
sizes. The reduced versions used the same compiled kernel and grid: K = 1984 and 7936 are whole
numbers of K tiles, and the 62 MiB read keeps its workgroup count. As a control, the 1 MiB read was
timed against itself. In each of ten repeats we shuffled the methods and timed the full and reduced
versions in back-to-back fresh processes, alternating their order. We report the change in the mean
of the ten process results, with a Welch 95% interval, and the share of same-repeat pairs in which
the reduced version reported less time. The power-bound GEMM's run paused for 24 min after 50 of its
140 processes.

Our reference used events at replay boundaries, discarding 25 s and averaging the next 5 s.
Each replay lasted at least 4 ms on average. We rotated 1,024 copies of the 1 MiB input, 32 of
the 64 MiB input, 64 of the GLM-5 weights and 32 of each power-bound GEMM tensor. Tensors below
1 MiB stayed fixed. Each rotated tensor passed at least 512 MiB of other copies between uses.

*Figure 3 (December 15).* On `0000:85:00.0`, we traced three loops on one stream with
`rocprofv3` 1.3.2 (`--sys-trace --selected-regions`). After an untimed pass, one event pair
bracketed 32 eager reads, four replays of 32 reads each on the same 1 MiB input, or three
eager calls of the 4096×4096×8192 FP16 power-bound GEMM (AITER `6350d6f0ca`). Each panel
shows 750 µs from the start of the first host launch call. We submitted more work on the
same stream after recording the stop event, before synchronizing. For the brackets in A and B,
we subtracted the first kernel's start timestamp from the 32nd kernel's end timestamp in
the trace. In B this selects only the first replay. We used a short graph to show how
later replays queue behind it.

*Clock accuracy (December 10).* The power-bound GEMM and the GEMM below the power limit of [a], with
every workgroup reading the GPU's cycle and time counters (`s_memtime`, `s_memrealtime`) at its
start and after its last stores. Each condition ran for 60 s back to back after a warm-up, with the
firmware metrics, the `gpu_metrics` file every 1 ms, and `amd-smi metric` every 5 s. Whether a command
disturbs running work was tested with a single-thread cache probe on the same GPU, 10 trials per command.

*Clock experiments (Figures 5 and 6).* Both used the gfx950 Gluon kernel in our AITER checkout
(`6350d6f0ca`) on MI355X `0000:65:00.0`, VBIOS build `00193069`, with a 1,400 W power limit.
We timed graph replays with rotating buffers of random-normal inputs. Each clock setting ran
in a separate process. After warm-up we interleaved four rounds of shuffled 5 s blocks,
excluding the first second of each block. We set caps with `amd-smi set -L sclk max` and
read the slowest compute die's clock from the firmware's 1 ms samples.

*Figure 5 and Table 4 (December 16).* We used the BF16 384×64640×4096 shape in
[AITER's tuning table](https://github.com/ROCm/aiter/blob/9a9140a38afe74e1b54e11a67c60b527129d932f/aiter/configs/model_configs/dsv4_bf16_tuned_gemm.csv#L851).
The table selects Torch. We explicitly ran two Gluon tiles, each with the original row
clamp and an experimental mask on loads of the left operand. Both tiles handle the last
columns identically. At 128 rows the mask compiles away; we show that run throughout.
Each replay used 256 launches over 256 input, four weight and 16 output buffers. Panel A
includes no added cap and caps of 1,500, 1,650, 1,700, 1,750, 1,800 and 2,080 MHz.
The last two did not constrain both tiles. For the smaller tile relative to the zero-padded
larger tile, the paired 95% confidence intervals across rounds were −5.15% ± 0.17 percentage
points under the 1,750 MHz cap and +1.03% ± 0.24 points with no added cap.

*Figure 6 and Table 5 (December 16).* We used the BF16 4096×4096×8192 GEMM with a
256×256 tile. The prologue fills 64 of the 128 operand registers used by the loop.
For the repeated BF16 pair only, we inserted one wait and 128 bitwise AND instructions
with an all-ones mask before the loop in both kernels. These preserve the contents of
the first 64 operand registers and copy them into the remaining registers. We checked the disassembly: within
each pair only the 64 hot-loop `ds_read_b128` instructions were removed.

Warm-up settled after 110 s at each setting. Each graph replay used 32 launches over
32 sets of buffers. Within each round we estimated cycles as time in µs × slowest-die
clock in MHz, then calculated the percentage change from the corresponding full kernel.
The bars show the mean change and the whiskers show paired 95% Student t confidence
intervals over four rounds. We calculated the time changes the same way.

Server manufacturers may vary configurations, which can yield different results. Performance may also
vary based on the use of the latest drivers and optimizations.

(kt-a-endnote-d)=

[d] Test Environment, model-shaped GEMM, buffer reuse and neighbor comparisons on MI355X

Testing conducted by AMD on December 11, 12, 14, 15 and 16, 2026, on the MI355X system and updated software of [c],
with FlyDSL 0.4.1. The GPUs used their default compute-clock policy and a 1,400 W power limit.

*Kernel.* The `64×4096×2048` BF16 GEMM uses the gfx950 configuration from AITER's
`glm5_bf16_tuned_gemm.csv` at `6350d6f0ca`: a `32×32×64` tile, eight pipeline stages, four waves per
workgroup, and no split-K. The two tiles along M and 128 along N give 256 workgroups. The harness
calls AITER's FlyDSL launcher with preallocated contiguous tensors and seeded random-normal inputs.
We checked its output against FP32 matrix multiplication. This is a microbenchmark of a
model-tuned kernel, not an inference run.

*Protocols.* The separate GLM-5 timing sweep uses three fresh processes per method, with all seven
methods repeated on each of three GPUs. Figure 1 uses the direct dispatch in [c].

*Buffer reuse (Figure 4, December 15).* All four examples come from the same MI355X
(`0000:95:00.0`), the device used for the original buffer comparison in [a]. We compared one
buffer set with 1,024 rotating copies of the 1 MiB input, 32 of the 64 MiB input, 64 of the
GLM-5 weights or 32 copies each of A, B and C for the power-bound GEMM. We used GPU events at
graph replay boundaries, without a profiler or per-call flush. Warm-up settled after 20 s for
both reads and the GLM-5 GEMM and 80 s for the power-bound GEMM.
We shuffled the two 5 s blocks in each of four paired rounds, excluded
the first second of each block and averaged the four percentage changes in time relative to
rotation. The paired 95% confidence intervals for these changes were ±0.10 percentage points
for the 1 MiB read, ±0.16 for the 64 MiB read, ±0.06 for GLM-5 and ±0.10 for the power-bound GEMM.
The power-bound GEMM used BF16 A, B and C.

For each condition, we multiplied the mean GPU-wide HBM bandwidth from the 1 ms firmware
metrics table (`DramBandwidthAcc`) by the mean time per launch. We compared these byte estimates using
rotating copies as the baseline. They include all HBM traffic during the measurement windows,
not just requests from the kernel's input loads. They are not cache hit rates.

*Remaining traffic (December 16).* On the same GPU and protocol, we repeated both GEMMs with
only some tensors rotating and one copy of the others: only the output, or only the inputs
(A and B for the power-bound GEMM, A for GLM-5). GLM-5's A and output rotated over
2,048 copies each.

*Launch counts (Figure 9 and supporting sweeps, December 12).* Both sweeps ran on `0000:65:00.0`,
in separate processes. Each kernel used the same buffer rotation when run alone and in a mix.
We warmed up by replaying the shuffled schedules until the aggregate change in graph timings
between successive windows was under 0.25%. Both runs passed: 162.4 s for the ratio sweep and
153.3 s for the grouping sweep. This tests the mix, not thermal equilibrium for each schedule.
We then ran five shuffled rounds of 3 s blocks. One second into each measured block, we enabled
`rocprofv3 --kernel-trace` for 0.25 s of graph submissions. Each kernel's time is the mean of
its own dispatch durations (GPU end timestamp minus start), compared with its solo mean in the
same round; no warm-up dispatches enter the result.
We checked the kernel names and launch order in every window. Figure 9 compares one launch each
with schedules in which the partner occupies about half the traced time. That share is the sum of
the partner's dispatch durations divided by the span from the first dispatch's start to the last
dispatch's end in each window, averaged over rounds. Socket power and the mean clock across the eight
compute dies are averaged over the last two seconds of each block, then across rounds. They are
not readings for an individual dispatch. The supporting sweep's error bars are pointwise 95%
Student-t confidence intervals on the five paired percentage changes, not on individual
dispatch times or across processes. As a repeatability check, we replayed the identical power-bound GEMM
graph on the same buffers under a second label. In the ratio sweep, the five paired differences
ranged from −0.75% to +0.09%; the mean was −0.26% (95% confidence interval ±0.51 percentage points).
Repeating both sweeps in fresh processes gave warm-ups of 162.3 s (ratios) and 102.2 s (grouping).
The ratio sweep's solo control changed by +0.31% (±0.62 percentage points). For the skinny GEMM,
the repeat 95% interval for 4:4 versus 1:1 was −7.6% to +3.1%.

*Below-limit pair (December 14).* On the same GPU, two fresh processes used the same
single-stream graph, buffer-rotation and selected-trace protocol, each warming up on its
own schedules for 48 s before five measured rounds. Neither process launched the power-bound
GEMM. Each included both solo graphs, an identical repeat of each, and 1:1, 2:1, 1:2 and
4:4 sequences (skinny GEMM launches : reads). At 1:1 the mean compute clock was 2,348 MHz
in the [first run](../../../../../projects/benchmarking/mre/results/blog/interleave_below_limit_dec14/summary.md)
and 2,344 MHz in the [repeat](../../../../../projects/benchmarking/mre/results/blog/interleave_below_limit_dec14_repeat/summary.md).
Power-limit residency is the fraction of time firmware reported the socket power limit active,
not the fraction of the power budget consumed.

*Launch-path check.* On `0000:65:00.0`, we timed the public FlyDSL launcher and the same compiled
dispatcher with its arguments prepared in advance. Both used the same stream and reused buffers.
Each reported loop time is the median of five loops of 4,000 calls, with one event pair per loop.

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
